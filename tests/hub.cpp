#include <fastllm_runtime/hub/fastllm_hub_v1.h>
#include <cstdio>
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed: %s\n", #x); return 1; } } while(false)

int main() {
    fhv1::Profile profile{"example", "test", 4096, 1, true, false, true, false, "mtp"};
    fhv1::Json json;
    fhv1::Meter meter;
    auto contains = [&](bool caps, fhv1::View key) {
        return json.render(profile, meter, caps).find(key) != fhv1::View::npos;
    };
    CHECK(contains(true, R"("image_input":false)"));
    profile.imageInput = true;
    CHECK(contains(true, R"("image_input":true)"));
    {
        fhv1::Run active(meter, 1);
        fhv1::Run busy(meter, 1);
        CHECK(active.pending && !busy.pending);
        CHECK(contains(false, R"("active":1)"));
        CHECK(contains(false, R"("rejected":1)"));
    }
    CHECK(contains(false, R"("failed":1)"));
    CHECK(contains(false, R"("active":0)"));
}
