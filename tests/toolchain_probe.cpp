// Toolchain probe: fails to *compile* if the C++26 features plgpu depends on are missing.
// Run it first on any new compiler or machine.
//
// Features checked:
//   - P2996 reflection: ^^, nonstatic_data_members_of, identifier_of, type_of
//   - P1306 expansion statements: template for
//   - P3491 define_static_string / define_static_array (promote constexpr results to static storage)
//   - P3394 annotations: [[=value]] on members, read back with annotations_of
//   - constexpr std::string building (the code generator's core operation)
#include <meta>
#include <print>
#include <string>
#include <string_view>

namespace probe {

struct Slot {
    int index;
};

struct SiluMulArgs {
    [[= Slot{0}]] float* act;
    [[= Slot{1}]] const float* gate_up;
    int n;
    int inter;
};

// std::to_string is not constexpr, so format integers by hand.
consteval std::string itoa(int v) {
    if (v == 0) return "0";
    std::string s;
    bool neg = v < 0;
    if (neg) v = -v;
    while (v > 0) {
        s.insert(s.begin(), char('0' + v % 10));
        v /= 10;
    }
    return neg ? "-" + s : s;
}

// Emit one "name@slot" entry per member, reading the slot from an annotation when present.
// The type is a template argument, not a function parameter: `template for` needs a constant range,
// and consteval function parameters are not constant expressions.
template <std::meta::info Type>
consteval std::string describe() {
    std::string out;
    int next = 0;
    template for (constexpr auto m : std::define_static_array(
                      std::meta::nonstatic_data_members_of(Type, std::meta::access_context::current()))) {
        int slot = next;
        for (auto a : std::meta::annotations_of(m)) {
            if (std::meta::type_of(a) == ^^const Slot) slot = std::meta::extract<Slot>(a).index;
        }
        next = slot + 1;
        out += std::string(std::meta::identifier_of(m)) + "@" + itoa(slot) + " ";
    }
    return out;
}

constexpr const char* kDescription = std::define_static_string(describe<^^SiluMulArgs>());
static_assert(std::string_view(kDescription) == "act@0 gate_up@1 n@2 inter@3 ");

}  // namespace probe

int main() {
    std::println("toolchain ok: {}", probe::kDescription);
    return 0;
}
